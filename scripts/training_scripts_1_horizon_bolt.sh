##### Instance-00    STL=18, seed%1==0, 126 commands
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt50_1008 -s 1008 -E linear -M ours --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt200_1008 -s 1008 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt300_1008 -s 1008 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt500_1008 -s 1008 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt800_1008 -s 1008 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt1000_1008 -s 1008 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt50_1008 -s 1008 -E linear -M ours --nt 50 -DC -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt200_1008 -s 1008 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt300_1008 -s 1008 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt500_1008 -s 1008 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt800_1008 -s 1008 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt1000_1008 -s 1008 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt50_1008 -s 1008 -E linear -M grad --nt 50 -DC -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt200_1008 -s 1008 -E linear -M grad --nt 200 -DC -i 18 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt300_1008 -s 1008 -E linear -M grad --nt 300 -DC -i 18 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt500_1008 -s 1008 -E linear -M grad --nt 500 -DC -i 18 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt800_1008 -s 1008 -E linear -M grad --nt 800 -DC -i 18 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt1000_1008 -s 1008 -E linear -M grad --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt50_1008 -s 1008 -E linear -M cem --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt200_1008 -s 1008 -E linear -M cem --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt300_1008 -s 1008 -E linear -M cem --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt500_1008 -s 1008 -E linear -M cem --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt800_1008 -s 1008 -E linear -M cem --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt1000_1008 -s 1008 -E linear -M cem --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt50_1008 -s 1008 -E linear -M tau-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt200_1008 -s 1008 -E linear -M tau-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt300_1008 -s 1008 -E linear -M tau-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt500_1008 -s 1008 -E linear -M tau-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt800_1008 -s 1008 -E linear -M tau-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt1000_1008 -s 1008 -E linear -M tau-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt50_1008 -s 1008 -E linear -M f-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt200_1008 -s 1008 -E linear -M f-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt300_1008 -s 1008 -E linear -M f-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt500_1008 -s 1008 -E linear -M f-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt800_1008 -s 1008 -E linear -M f-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt1000_1008 -s 1008 -E linear -M f-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt50_1008 -s 1008 -E linear -M rnn --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt200_1008 -s 1008 -E linear -M rnn --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt300_1008 -s 1008 -E linear -M rnn --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt500_1008 -s 1008 -E linear -M rnn --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt800_1008 -s 1008 -E linear -M rnn --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt1000_1008 -s 1008 -E linear -M rnn --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt50_1010 -s 1010 -E linear -M ours --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt200_1010 -s 1010 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt300_1010 -s 1010 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt500_1010 -s 1010 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt800_1010 -s 1010 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt1000_1010 -s 1010 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt50_1010 -s 1010 -E linear -M ours --nt 50 -DC -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt200_1010 -s 1010 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt300_1010 -s 1010 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt500_1010 -s 1010 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt800_1010 -s 1010 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt1000_1010 -s 1010 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt50_1010 -s 1010 -E linear -M grad --nt 50 -DC -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt200_1010 -s 1010 -E linear -M grad --nt 200 -DC -i 18 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt300_1010 -s 1010 -E linear -M grad --nt 300 -DC -i 18 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt500_1010 -s 1010 -E linear -M grad --nt 500 -DC -i 18 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt800_1010 -s 1010 -E linear -M grad --nt 800 -DC -i 18 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt1000_1010 -s 1010 -E linear -M grad --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt50_1010 -s 1010 -E linear -M cem --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt200_1010 -s 1010 -E linear -M cem --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt300_1010 -s 1010 -E linear -M cem --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt500_1010 -s 1010 -E linear -M cem --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt800_1010 -s 1010 -E linear -M cem --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt1000_1010 -s 1010 -E linear -M cem --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt50_1010 -s 1010 -E linear -M tau-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt200_1010 -s 1010 -E linear -M tau-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt300_1010 -s 1010 -E linear -M tau-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt500_1010 -s 1010 -E linear -M tau-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt800_1010 -s 1010 -E linear -M tau-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt1000_1010 -s 1010 -E linear -M tau-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt50_1010 -s 1010 -E linear -M f-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt200_1010 -s 1010 -E linear -M f-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt300_1010 -s 1010 -E linear -M f-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt500_1010 -s 1010 -E linear -M f-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt800_1010 -s 1010 -E linear -M f-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt1000_1010 -s 1010 -E linear -M f-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt50_1010 -s 1010 -E linear -M rnn --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt200_1010 -s 1010 -E linear -M rnn --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt300_1010 -s 1010 -E linear -M rnn --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt500_1010 -s 1010 -E linear -M rnn --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt800_1010 -s 1010 -E linear -M rnn --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt1000_1010 -s 1010 -E linear -M rnn --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt50_1012 -s 1012 -E linear -M ours --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt200_1012 -s 1012 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt300_1012 -s 1012 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt500_1012 -s 1012 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt800_1012 -s 1012 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt1000_1012 -s 1012 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt50_1012 -s 1012 -E linear -M ours --nt 50 -DC -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt200_1012 -s 1012 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt300_1012 -s 1012 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt500_1012 -s 1012 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt800_1012 -s 1012 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt1000_1012 -s 1012 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt50_1012 -s 1012 -E linear -M grad --nt 50 -DC -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt200_1012 -s 1012 -E linear -M grad --nt 200 -DC -i 18 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt300_1012 -s 1012 -E linear -M grad --nt 300 -DC -i 18 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt500_1012 -s 1012 -E linear -M grad --nt 500 -DC -i 18 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt800_1012 -s 1012 -E linear -M grad --nt 800 -DC -i 18 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt1000_1012 -s 1012 -E linear -M grad --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt50_1012 -s 1012 -E linear -M cem --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt200_1012 -s 1012 -E linear -M cem --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt300_1012 -s 1012 -E linear -M cem --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt500_1012 -s 1012 -E linear -M cem --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt800_1012 -s 1012 -E linear -M cem --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt1000_1012 -s 1012 -E linear -M cem --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt50_1012 -s 1012 -E linear -M tau-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt200_1012 -s 1012 -E linear -M tau-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt300_1012 -s 1012 -E linear -M tau-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt500_1012 -s 1012 -E linear -M tau-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt800_1012 -s 1012 -E linear -M tau-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt1000_1012 -s 1012 -E linear -M tau-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt50_1012 -s 1012 -E linear -M f-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt200_1012 -s 1012 -E linear -M f-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt300_1012 -s 1012 -E linear -M f-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt500_1012 -s 1012 -E linear -M f-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt800_1012 -s 1012 -E linear -M f-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt1000_1012 -s 1012 -E linear -M f-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt50_1012 -s 1012 -E linear -M rnn --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt200_1012 -s 1012 -E linear -M rnn --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt300_1012 -s 1012 -E linear -M rnn --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt500_1012 -s 1012 -E linear -M rnn --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt800_1012 -s 1012 -E linear -M rnn --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt1000_1012 -s 1012 -E linear -M rnn --nt 1000 -DC -i 18 -T 1000 --dt 0.02


##### Instance-01    STL=18, seed%1==1, 168 commands
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt50_1007 -s 1007 -E linear -M ours --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt200_1007 -s 1007 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt300_1007 -s 1007 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt500_1007 -s 1007 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt800_1007 -s 1007 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt1000_1007 -s 1007 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt50_1007 -s 1007 -E linear -M ours --nt 50 -DC -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt200_1007 -s 1007 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt300_1007 -s 1007 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt500_1007 -s 1007 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt800_1007 -s 1007 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt1000_1007 -s 1007 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt50_1007 -s 1007 -E linear -M grad --nt 50 -DC -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt200_1007 -s 1007 -E linear -M grad --nt 200 -DC -i 18 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt300_1007 -s 1007 -E linear -M grad --nt 300 -DC -i 18 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt500_1007 -s 1007 -E linear -M grad --nt 500 -DC -i 18 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt800_1007 -s 1007 -E linear -M grad --nt 800 -DC -i 18 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt1000_1007 -s 1007 -E linear -M grad --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt50_1007 -s 1007 -E linear -M cem --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt200_1007 -s 1007 -E linear -M cem --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt300_1007 -s 1007 -E linear -M cem --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt500_1007 -s 1007 -E linear -M cem --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt800_1007 -s 1007 -E linear -M cem --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt1000_1007 -s 1007 -E linear -M cem --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt50_1007 -s 1007 -E linear -M tau-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt200_1007 -s 1007 -E linear -M tau-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt300_1007 -s 1007 -E linear -M tau-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt500_1007 -s 1007 -E linear -M tau-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt800_1007 -s 1007 -E linear -M tau-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt1000_1007 -s 1007 -E linear -M tau-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt50_1007 -s 1007 -E linear -M f-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt200_1007 -s 1007 -E linear -M f-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt300_1007 -s 1007 -E linear -M f-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt500_1007 -s 1007 -E linear -M f-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt800_1007 -s 1007 -E linear -M f-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt1000_1007 -s 1007 -E linear -M f-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt50_1007 -s 1007 -E linear -M rnn --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt200_1007 -s 1007 -E linear -M rnn --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt300_1007 -s 1007 -E linear -M rnn --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt500_1007 -s 1007 -E linear -M rnn --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt800_1007 -s 1007 -E linear -M rnn --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt1000_1007 -s 1007 -E linear -M rnn --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt50_1009 -s 1009 -E linear -M ours --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt200_1009 -s 1009 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt300_1009 -s 1009 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt500_1009 -s 1009 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt800_1009 -s 1009 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt1000_1009 -s 1009 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt50_1009 -s 1009 -E linear -M ours --nt 50 -DC -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt200_1009 -s 1009 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt300_1009 -s 1009 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt500_1009 -s 1009 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt800_1009 -s 1009 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt1000_1009 -s 1009 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt50_1009 -s 1009 -E linear -M grad --nt 50 -DC -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt200_1009 -s 1009 -E linear -M grad --nt 200 -DC -i 18 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt300_1009 -s 1009 -E linear -M grad --nt 300 -DC -i 18 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt500_1009 -s 1009 -E linear -M grad --nt 500 -DC -i 18 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt800_1009 -s 1009 -E linear -M grad --nt 800 -DC -i 18 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt1000_1009 -s 1009 -E linear -M grad --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt50_1009 -s 1009 -E linear -M cem --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt200_1009 -s 1009 -E linear -M cem --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt300_1009 -s 1009 -E linear -M cem --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt500_1009 -s 1009 -E linear -M cem --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt800_1009 -s 1009 -E linear -M cem --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt1000_1009 -s 1009 -E linear -M cem --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt50_1009 -s 1009 -E linear -M tau-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt200_1009 -s 1009 -E linear -M tau-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt300_1009 -s 1009 -E linear -M tau-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt500_1009 -s 1009 -E linear -M tau-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt800_1009 -s 1009 -E linear -M tau-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt1000_1009 -s 1009 -E linear -M tau-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt50_1009 -s 1009 -E linear -M f-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt200_1009 -s 1009 -E linear -M f-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt300_1009 -s 1009 -E linear -M f-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt500_1009 -s 1009 -E linear -M f-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt800_1009 -s 1009 -E linear -M f-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt1000_1009 -s 1009 -E linear -M f-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt50_1009 -s 1009 -E linear -M rnn --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt200_1009 -s 1009 -E linear -M rnn --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt300_1009 -s 1009 -E linear -M rnn --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt500_1009 -s 1009 -E linear -M rnn --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt800_1009 -s 1009 -E linear -M rnn --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt1000_1009 -s 1009 -E linear -M rnn --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt50_1011 -s 1011 -E linear -M ours --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt200_1011 -s 1011 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt300_1011 -s 1011 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt500_1011 -s 1011 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt800_1011 -s 1011 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt1000_1011 -s 1011 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt50_1011 -s 1011 -E linear -M ours --nt 50 -DC -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt200_1011 -s 1011 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt300_1011 -s 1011 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt500_1011 -s 1011 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt800_1011 -s 1011 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt1000_1011 -s 1011 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt50_1011 -s 1011 -E linear -M grad --nt 50 -DC -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt200_1011 -s 1011 -E linear -M grad --nt 200 -DC -i 18 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt300_1011 -s 1011 -E linear -M grad --nt 300 -DC -i 18 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt500_1011 -s 1011 -E linear -M grad --nt 500 -DC -i 18 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt800_1011 -s 1011 -E linear -M grad --nt 800 -DC -i 18 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt1000_1011 -s 1011 -E linear -M grad --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt50_1011 -s 1011 -E linear -M cem --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt200_1011 -s 1011 -E linear -M cem --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt300_1011 -s 1011 -E linear -M cem --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt500_1011 -s 1011 -E linear -M cem --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt800_1011 -s 1011 -E linear -M cem --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt1000_1011 -s 1011 -E linear -M cem --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt50_1011 -s 1011 -E linear -M tau-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt200_1011 -s 1011 -E linear -M tau-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt300_1011 -s 1011 -E linear -M tau-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt500_1011 -s 1011 -E linear -M tau-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt800_1011 -s 1011 -E linear -M tau-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt1000_1011 -s 1011 -E linear -M tau-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt50_1011 -s 1011 -E linear -M f-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt200_1011 -s 1011 -E linear -M f-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt300_1011 -s 1011 -E linear -M f-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt500_1011 -s 1011 -E linear -M f-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt800_1011 -s 1011 -E linear -M f-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt1000_1011 -s 1011 -E linear -M f-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt50_1011 -s 1011 -E linear -M rnn --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt200_1011 -s 1011 -E linear -M rnn --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt300_1011 -s 1011 -E linear -M rnn --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt500_1011 -s 1011 -E linear -M rnn --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt800_1011 -s 1011 -E linear -M rnn --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt1000_1011 -s 1011 -E linear -M rnn --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt50_1013 -s 1013 -E linear -M ours --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt200_1013 -s 1013 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt300_1013 -s 1013 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt500_1013 -s 1013 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt800_1013 -s 1013 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_18_nt1000_1013 -s 1013 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt50_1013 -s 1013 -E linear -M ours --nt 50 -DC -i 18 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt200_1013 -s 1013 -E linear -M ours --nt 200 -DC -i 18 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt300_1013 -s 1013 -E linear -M ours --nt 300 -DC -i 18 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt500_1013 -s 1013 -E linear -M ours --nt 500 -DC -i 18 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt800_1013 -s 1013 -E linear -M ours --nt 800 -DC -i 18 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_18_nt1000_1013 -s 1013 -E linear -M ours --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt50_1013 -s 1013 -E linear -M grad --nt 50 -DC -i 18 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt200_1013 -s 1013 -E linear -M grad --nt 200 -DC -i 18 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt300_1013 -s 1013 -E linear -M grad --nt 300 -DC -i 18 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt500_1013 -s 1013 -E linear -M grad --nt 500 -DC -i 18 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt800_1013 -s 1013 -E linear -M grad --nt 800 -DC -i 18 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_18_nt1000_1013 -s 1013 -E linear -M grad --nt 1000 -DC -i 18 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt50_1013 -s 1013 -E linear -M cem --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt200_1013 -s 1013 -E linear -M cem --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt300_1013 -s 1013 -E linear -M cem --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt500_1013 -s 1013 -E linear -M cem --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt800_1013 -s 1013 -E linear -M cem --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_18_nt1000_1013 -s 1013 -E linear -M cem --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt50_1013 -s 1013 -E linear -M tau-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt200_1013 -s 1013 -E linear -M tau-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt300_1013 -s 1013 -E linear -M tau-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt500_1013 -s 1013 -E linear -M tau-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt800_1013 -s 1013 -E linear -M tau-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_18_nt1000_1013 -s 1013 -E linear -M tau-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt50_1013 -s 1013 -E linear -M f-mdp --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt200_1013 -s 1013 -E linear -M f-mdp --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt300_1013 -s 1013 -E linear -M f-mdp --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt500_1013 -s 1013 -E linear -M f-mdp --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt800_1013 -s 1013 -E linear -M f-mdp --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_18_nt1000_1013 -s 1013 -E linear -M f-mdp --nt 1000 -DC -i 18 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt50_1013 -s 1013 -E linear -M rnn --nt 50 -DC -i 18 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt200_1013 -s 1013 -E linear -M rnn --nt 200 -DC -i 18 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt300_1013 -s 1013 -E linear -M rnn --nt 300 -DC -i 18 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt500_1013 -s 1013 -E linear -M rnn --nt 500 -DC -i 18 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt800_1013 -s 1013 -E linear -M rnn --nt 800 -DC -i 18 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_18_nt1000_1013 -s 1013 -E linear -M rnn --nt 1000 -DC -i 18 -T 1000 --dt 0.02


##### Instance-02    STL=19, seed%1==0, 126 commands
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt50_1008 -s 1008 -E linear -M ours --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt200_1008 -s 1008 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt300_1008 -s 1008 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt500_1008 -s 1008 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt800_1008 -s 1008 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt1000_1008 -s 1008 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt50_1008 -s 1008 -E linear -M ours --nt 50 -DC -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt200_1008 -s 1008 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt300_1008 -s 1008 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt500_1008 -s 1008 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt800_1008 -s 1008 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt1000_1008 -s 1008 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt50_1008 -s 1008 -E linear -M grad --nt 50 -DC -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt200_1008 -s 1008 -E linear -M grad --nt 200 -DC -i 19 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt300_1008 -s 1008 -E linear -M grad --nt 300 -DC -i 19 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt500_1008 -s 1008 -E linear -M grad --nt 500 -DC -i 19 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt800_1008 -s 1008 -E linear -M grad --nt 800 -DC -i 19 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt1000_1008 -s 1008 -E linear -M grad --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt50_1008 -s 1008 -E linear -M cem --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt200_1008 -s 1008 -E linear -M cem --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt300_1008 -s 1008 -E linear -M cem --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt500_1008 -s 1008 -E linear -M cem --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt800_1008 -s 1008 -E linear -M cem --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt1000_1008 -s 1008 -E linear -M cem --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt50_1008 -s 1008 -E linear -M tau-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt200_1008 -s 1008 -E linear -M tau-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt300_1008 -s 1008 -E linear -M tau-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt500_1008 -s 1008 -E linear -M tau-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt800_1008 -s 1008 -E linear -M tau-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt1000_1008 -s 1008 -E linear -M tau-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt50_1008 -s 1008 -E linear -M f-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt200_1008 -s 1008 -E linear -M f-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt300_1008 -s 1008 -E linear -M f-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt500_1008 -s 1008 -E linear -M f-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt800_1008 -s 1008 -E linear -M f-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt1000_1008 -s 1008 -E linear -M f-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt50_1008 -s 1008 -E linear -M rnn --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt200_1008 -s 1008 -E linear -M rnn --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt300_1008 -s 1008 -E linear -M rnn --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt500_1008 -s 1008 -E linear -M rnn --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt800_1008 -s 1008 -E linear -M rnn --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt1000_1008 -s 1008 -E linear -M rnn --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt50_1010 -s 1010 -E linear -M ours --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt200_1010 -s 1010 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt300_1010 -s 1010 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt500_1010 -s 1010 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt800_1010 -s 1010 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt1000_1010 -s 1010 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt50_1010 -s 1010 -E linear -M ours --nt 50 -DC -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt200_1010 -s 1010 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt300_1010 -s 1010 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt500_1010 -s 1010 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt800_1010 -s 1010 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt1000_1010 -s 1010 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt50_1010 -s 1010 -E linear -M grad --nt 50 -DC -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt200_1010 -s 1010 -E linear -M grad --nt 200 -DC -i 19 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt300_1010 -s 1010 -E linear -M grad --nt 300 -DC -i 19 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt500_1010 -s 1010 -E linear -M grad --nt 500 -DC -i 19 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt800_1010 -s 1010 -E linear -M grad --nt 800 -DC -i 19 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt1000_1010 -s 1010 -E linear -M grad --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt50_1010 -s 1010 -E linear -M cem --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt200_1010 -s 1010 -E linear -M cem --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt300_1010 -s 1010 -E linear -M cem --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt500_1010 -s 1010 -E linear -M cem --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt800_1010 -s 1010 -E linear -M cem --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt1000_1010 -s 1010 -E linear -M cem --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt50_1010 -s 1010 -E linear -M tau-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt200_1010 -s 1010 -E linear -M tau-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt300_1010 -s 1010 -E linear -M tau-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt500_1010 -s 1010 -E linear -M tau-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt800_1010 -s 1010 -E linear -M tau-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt1000_1010 -s 1010 -E linear -M tau-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt50_1010 -s 1010 -E linear -M f-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt200_1010 -s 1010 -E linear -M f-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt300_1010 -s 1010 -E linear -M f-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt500_1010 -s 1010 -E linear -M f-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt800_1010 -s 1010 -E linear -M f-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt1000_1010 -s 1010 -E linear -M f-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt50_1010 -s 1010 -E linear -M rnn --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt200_1010 -s 1010 -E linear -M rnn --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt300_1010 -s 1010 -E linear -M rnn --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt500_1010 -s 1010 -E linear -M rnn --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt800_1010 -s 1010 -E linear -M rnn --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt1000_1010 -s 1010 -E linear -M rnn --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt50_1012 -s 1012 -E linear -M ours --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt200_1012 -s 1012 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt300_1012 -s 1012 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt500_1012 -s 1012 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt800_1012 -s 1012 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt1000_1012 -s 1012 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt50_1012 -s 1012 -E linear -M ours --nt 50 -DC -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt200_1012 -s 1012 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt300_1012 -s 1012 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt500_1012 -s 1012 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt800_1012 -s 1012 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt1000_1012 -s 1012 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt50_1012 -s 1012 -E linear -M grad --nt 50 -DC -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt200_1012 -s 1012 -E linear -M grad --nt 200 -DC -i 19 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt300_1012 -s 1012 -E linear -M grad --nt 300 -DC -i 19 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt500_1012 -s 1012 -E linear -M grad --nt 500 -DC -i 19 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt800_1012 -s 1012 -E linear -M grad --nt 800 -DC -i 19 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt1000_1012 -s 1012 -E linear -M grad --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt50_1012 -s 1012 -E linear -M cem --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt200_1012 -s 1012 -E linear -M cem --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt300_1012 -s 1012 -E linear -M cem --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt500_1012 -s 1012 -E linear -M cem --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt800_1012 -s 1012 -E linear -M cem --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt1000_1012 -s 1012 -E linear -M cem --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt50_1012 -s 1012 -E linear -M tau-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt200_1012 -s 1012 -E linear -M tau-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt300_1012 -s 1012 -E linear -M tau-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt500_1012 -s 1012 -E linear -M tau-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt800_1012 -s 1012 -E linear -M tau-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt1000_1012 -s 1012 -E linear -M tau-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt50_1012 -s 1012 -E linear -M f-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt200_1012 -s 1012 -E linear -M f-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt300_1012 -s 1012 -E linear -M f-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt500_1012 -s 1012 -E linear -M f-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt800_1012 -s 1012 -E linear -M f-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt1000_1012 -s 1012 -E linear -M f-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt50_1012 -s 1012 -E linear -M rnn --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt200_1012 -s 1012 -E linear -M rnn --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt300_1012 -s 1012 -E linear -M rnn --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt500_1012 -s 1012 -E linear -M rnn --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt800_1012 -s 1012 -E linear -M rnn --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt1000_1012 -s 1012 -E linear -M rnn --nt 1000 -DC -i 19 -T 1000 --dt 0.02


##### Instance-03    STL=19, seed%1==1, 168 commands
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt50_1007 -s 1007 -E linear -M ours --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt200_1007 -s 1007 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt300_1007 -s 1007 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt500_1007 -s 1007 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt800_1007 -s 1007 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt1000_1007 -s 1007 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt50_1007 -s 1007 -E linear -M ours --nt 50 -DC -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt200_1007 -s 1007 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt300_1007 -s 1007 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt500_1007 -s 1007 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt800_1007 -s 1007 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt1000_1007 -s 1007 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt50_1007 -s 1007 -E linear -M grad --nt 50 -DC -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt200_1007 -s 1007 -E linear -M grad --nt 200 -DC -i 19 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt300_1007 -s 1007 -E linear -M grad --nt 300 -DC -i 19 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt500_1007 -s 1007 -E linear -M grad --nt 500 -DC -i 19 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt800_1007 -s 1007 -E linear -M grad --nt 800 -DC -i 19 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt1000_1007 -s 1007 -E linear -M grad --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt50_1007 -s 1007 -E linear -M cem --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt200_1007 -s 1007 -E linear -M cem --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt300_1007 -s 1007 -E linear -M cem --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt500_1007 -s 1007 -E linear -M cem --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt800_1007 -s 1007 -E linear -M cem --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt1000_1007 -s 1007 -E linear -M cem --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt50_1007 -s 1007 -E linear -M tau-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt200_1007 -s 1007 -E linear -M tau-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt300_1007 -s 1007 -E linear -M tau-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt500_1007 -s 1007 -E linear -M tau-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt800_1007 -s 1007 -E linear -M tau-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt1000_1007 -s 1007 -E linear -M tau-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt50_1007 -s 1007 -E linear -M f-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt200_1007 -s 1007 -E linear -M f-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt300_1007 -s 1007 -E linear -M f-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt500_1007 -s 1007 -E linear -M f-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt800_1007 -s 1007 -E linear -M f-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt1000_1007 -s 1007 -E linear -M f-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt50_1007 -s 1007 -E linear -M rnn --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt200_1007 -s 1007 -E linear -M rnn --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt300_1007 -s 1007 -E linear -M rnn --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt500_1007 -s 1007 -E linear -M rnn --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt800_1007 -s 1007 -E linear -M rnn --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt1000_1007 -s 1007 -E linear -M rnn --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt50_1009 -s 1009 -E linear -M ours --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt200_1009 -s 1009 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt300_1009 -s 1009 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt500_1009 -s 1009 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt800_1009 -s 1009 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt1000_1009 -s 1009 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt50_1009 -s 1009 -E linear -M ours --nt 50 -DC -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt200_1009 -s 1009 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt300_1009 -s 1009 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt500_1009 -s 1009 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt800_1009 -s 1009 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt1000_1009 -s 1009 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt50_1009 -s 1009 -E linear -M grad --nt 50 -DC -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt200_1009 -s 1009 -E linear -M grad --nt 200 -DC -i 19 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt300_1009 -s 1009 -E linear -M grad --nt 300 -DC -i 19 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt500_1009 -s 1009 -E linear -M grad --nt 500 -DC -i 19 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt800_1009 -s 1009 -E linear -M grad --nt 800 -DC -i 19 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt1000_1009 -s 1009 -E linear -M grad --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt50_1009 -s 1009 -E linear -M cem --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt200_1009 -s 1009 -E linear -M cem --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt300_1009 -s 1009 -E linear -M cem --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt500_1009 -s 1009 -E linear -M cem --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt800_1009 -s 1009 -E linear -M cem --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt1000_1009 -s 1009 -E linear -M cem --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt50_1009 -s 1009 -E linear -M tau-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt200_1009 -s 1009 -E linear -M tau-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt300_1009 -s 1009 -E linear -M tau-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt500_1009 -s 1009 -E linear -M tau-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt800_1009 -s 1009 -E linear -M tau-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt1000_1009 -s 1009 -E linear -M tau-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt50_1009 -s 1009 -E linear -M f-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt200_1009 -s 1009 -E linear -M f-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt300_1009 -s 1009 -E linear -M f-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt500_1009 -s 1009 -E linear -M f-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt800_1009 -s 1009 -E linear -M f-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt1000_1009 -s 1009 -E linear -M f-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt50_1009 -s 1009 -E linear -M rnn --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt200_1009 -s 1009 -E linear -M rnn --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt300_1009 -s 1009 -E linear -M rnn --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt500_1009 -s 1009 -E linear -M rnn --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt800_1009 -s 1009 -E linear -M rnn --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt1000_1009 -s 1009 -E linear -M rnn --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt50_1011 -s 1011 -E linear -M ours --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt200_1011 -s 1011 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt300_1011 -s 1011 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt500_1011 -s 1011 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt800_1011 -s 1011 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt1000_1011 -s 1011 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt50_1011 -s 1011 -E linear -M ours --nt 50 -DC -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt200_1011 -s 1011 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt300_1011 -s 1011 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt500_1011 -s 1011 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt800_1011 -s 1011 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt1000_1011 -s 1011 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt50_1011 -s 1011 -E linear -M grad --nt 50 -DC -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt200_1011 -s 1011 -E linear -M grad --nt 200 -DC -i 19 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt300_1011 -s 1011 -E linear -M grad --nt 300 -DC -i 19 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt500_1011 -s 1011 -E linear -M grad --nt 500 -DC -i 19 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt800_1011 -s 1011 -E linear -M grad --nt 800 -DC -i 19 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt1000_1011 -s 1011 -E linear -M grad --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt50_1011 -s 1011 -E linear -M cem --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt200_1011 -s 1011 -E linear -M cem --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt300_1011 -s 1011 -E linear -M cem --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt500_1011 -s 1011 -E linear -M cem --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt800_1011 -s 1011 -E linear -M cem --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt1000_1011 -s 1011 -E linear -M cem --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt50_1011 -s 1011 -E linear -M tau-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt200_1011 -s 1011 -E linear -M tau-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt300_1011 -s 1011 -E linear -M tau-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt500_1011 -s 1011 -E linear -M tau-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt800_1011 -s 1011 -E linear -M tau-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt1000_1011 -s 1011 -E linear -M tau-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt50_1011 -s 1011 -E linear -M f-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt200_1011 -s 1011 -E linear -M f-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt300_1011 -s 1011 -E linear -M f-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt500_1011 -s 1011 -E linear -M f-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt800_1011 -s 1011 -E linear -M f-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt1000_1011 -s 1011 -E linear -M f-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt50_1011 -s 1011 -E linear -M rnn --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt200_1011 -s 1011 -E linear -M rnn --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt300_1011 -s 1011 -E linear -M rnn --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt500_1011 -s 1011 -E linear -M rnn --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt800_1011 -s 1011 -E linear -M rnn --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt1000_1011 -s 1011 -E linear -M rnn --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt50_1013 -s 1013 -E linear -M ours --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt200_1013 -s 1013 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt300_1013 -s 1013 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt500_1013 -s 1013 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt800_1013 -s 1013 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_19_nt1000_1013 -s 1013 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt50_1013 -s 1013 -E linear -M ours --nt 50 -DC -i 19 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt200_1013 -s 1013 -E linear -M ours --nt 200 -DC -i 19 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt300_1013 -s 1013 -E linear -M ours --nt 300 -DC -i 19 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt500_1013 -s 1013 -E linear -M ours --nt 500 -DC -i 19 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt800_1013 -s 1013 -E linear -M ours --nt 800 -DC -i 19 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_19_nt1000_1013 -s 1013 -E linear -M ours --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt50_1013 -s 1013 -E linear -M grad --nt 50 -DC -i 19 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt200_1013 -s 1013 -E linear -M grad --nt 200 -DC -i 19 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt300_1013 -s 1013 -E linear -M grad --nt 300 -DC -i 19 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt500_1013 -s 1013 -E linear -M grad --nt 500 -DC -i 19 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt800_1013 -s 1013 -E linear -M grad --nt 800 -DC -i 19 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_19_nt1000_1013 -s 1013 -E linear -M grad --nt 1000 -DC -i 19 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt50_1013 -s 1013 -E linear -M cem --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt200_1013 -s 1013 -E linear -M cem --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt300_1013 -s 1013 -E linear -M cem --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt500_1013 -s 1013 -E linear -M cem --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt800_1013 -s 1013 -E linear -M cem --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_19_nt1000_1013 -s 1013 -E linear -M cem --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt50_1013 -s 1013 -E linear -M tau-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt200_1013 -s 1013 -E linear -M tau-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt300_1013 -s 1013 -E linear -M tau-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt500_1013 -s 1013 -E linear -M tau-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt800_1013 -s 1013 -E linear -M tau-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_19_nt1000_1013 -s 1013 -E linear -M tau-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt50_1013 -s 1013 -E linear -M f-mdp --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt200_1013 -s 1013 -E linear -M f-mdp --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt300_1013 -s 1013 -E linear -M f-mdp --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt500_1013 -s 1013 -E linear -M f-mdp --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt800_1013 -s 1013 -E linear -M f-mdp --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_19_nt1000_1013 -s 1013 -E linear -M f-mdp --nt 1000 -DC -i 19 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt50_1013 -s 1013 -E linear -M rnn --nt 50 -DC -i 19 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt200_1013 -s 1013 -E linear -M rnn --nt 200 -DC -i 19 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt300_1013 -s 1013 -E linear -M rnn --nt 300 -DC -i 19 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt500_1013 -s 1013 -E linear -M rnn --nt 500 -DC -i 19 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt800_1013 -s 1013 -E linear -M rnn --nt 800 -DC -i 19 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_19_nt1000_1013 -s 1013 -E linear -M rnn --nt 1000 -DC -i 19 -T 1000 --dt 0.02


##### Instance-04    STL=20, seed%1==0, 126 commands
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt50_1008 -s 1008 -E linear -M ours --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt200_1008 -s 1008 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt300_1008 -s 1008 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt500_1008 -s 1008 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt800_1008 -s 1008 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt1000_1008 -s 1008 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt50_1008 -s 1008 -E linear -M ours --nt 50 -DC -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt200_1008 -s 1008 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt300_1008 -s 1008 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt500_1008 -s 1008 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt800_1008 -s 1008 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt1000_1008 -s 1008 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt50_1008 -s 1008 -E linear -M grad --nt 50 -DC -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt200_1008 -s 1008 -E linear -M grad --nt 200 -DC -i 20 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt300_1008 -s 1008 -E linear -M grad --nt 300 -DC -i 20 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt500_1008 -s 1008 -E linear -M grad --nt 500 -DC -i 20 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt800_1008 -s 1008 -E linear -M grad --nt 800 -DC -i 20 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt1000_1008 -s 1008 -E linear -M grad --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt50_1008 -s 1008 -E linear -M cem --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt200_1008 -s 1008 -E linear -M cem --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt300_1008 -s 1008 -E linear -M cem --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt500_1008 -s 1008 -E linear -M cem --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt800_1008 -s 1008 -E linear -M cem --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt1000_1008 -s 1008 -E linear -M cem --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt50_1008 -s 1008 -E linear -M tau-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt200_1008 -s 1008 -E linear -M tau-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt300_1008 -s 1008 -E linear -M tau-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt500_1008 -s 1008 -E linear -M tau-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt800_1008 -s 1008 -E linear -M tau-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt1000_1008 -s 1008 -E linear -M tau-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt50_1008 -s 1008 -E linear -M f-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt200_1008 -s 1008 -E linear -M f-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt300_1008 -s 1008 -E linear -M f-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt500_1008 -s 1008 -E linear -M f-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt800_1008 -s 1008 -E linear -M f-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt1000_1008 -s 1008 -E linear -M f-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt50_1008 -s 1008 -E linear -M rnn --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt200_1008 -s 1008 -E linear -M rnn --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt300_1008 -s 1008 -E linear -M rnn --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt500_1008 -s 1008 -E linear -M rnn --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt800_1008 -s 1008 -E linear -M rnn --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt1000_1008 -s 1008 -E linear -M rnn --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt50_1010 -s 1010 -E linear -M ours --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt200_1010 -s 1010 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt300_1010 -s 1010 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt500_1010 -s 1010 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt800_1010 -s 1010 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt1000_1010 -s 1010 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt50_1010 -s 1010 -E linear -M ours --nt 50 -DC -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt200_1010 -s 1010 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt300_1010 -s 1010 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt500_1010 -s 1010 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt800_1010 -s 1010 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt1000_1010 -s 1010 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt50_1010 -s 1010 -E linear -M grad --nt 50 -DC -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt200_1010 -s 1010 -E linear -M grad --nt 200 -DC -i 20 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt300_1010 -s 1010 -E linear -M grad --nt 300 -DC -i 20 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt500_1010 -s 1010 -E linear -M grad --nt 500 -DC -i 20 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt800_1010 -s 1010 -E linear -M grad --nt 800 -DC -i 20 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt1000_1010 -s 1010 -E linear -M grad --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt50_1010 -s 1010 -E linear -M cem --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt200_1010 -s 1010 -E linear -M cem --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt300_1010 -s 1010 -E linear -M cem --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt500_1010 -s 1010 -E linear -M cem --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt800_1010 -s 1010 -E linear -M cem --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt1000_1010 -s 1010 -E linear -M cem --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt50_1010 -s 1010 -E linear -M tau-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt200_1010 -s 1010 -E linear -M tau-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt300_1010 -s 1010 -E linear -M tau-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt500_1010 -s 1010 -E linear -M tau-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt800_1010 -s 1010 -E linear -M tau-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt1000_1010 -s 1010 -E linear -M tau-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt50_1010 -s 1010 -E linear -M f-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt200_1010 -s 1010 -E linear -M f-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt300_1010 -s 1010 -E linear -M f-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt500_1010 -s 1010 -E linear -M f-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt800_1010 -s 1010 -E linear -M f-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt1000_1010 -s 1010 -E linear -M f-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt50_1010 -s 1010 -E linear -M rnn --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt200_1010 -s 1010 -E linear -M rnn --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt300_1010 -s 1010 -E linear -M rnn --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt500_1010 -s 1010 -E linear -M rnn --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt800_1010 -s 1010 -E linear -M rnn --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt1000_1010 -s 1010 -E linear -M rnn --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt50_1012 -s 1012 -E linear -M ours --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt200_1012 -s 1012 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt300_1012 -s 1012 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt500_1012 -s 1012 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt800_1012 -s 1012 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt1000_1012 -s 1012 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt50_1012 -s 1012 -E linear -M ours --nt 50 -DC -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt200_1012 -s 1012 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt300_1012 -s 1012 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt500_1012 -s 1012 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt800_1012 -s 1012 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt1000_1012 -s 1012 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt50_1012 -s 1012 -E linear -M grad --nt 50 -DC -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt200_1012 -s 1012 -E linear -M grad --nt 200 -DC -i 20 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt300_1012 -s 1012 -E linear -M grad --nt 300 -DC -i 20 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt500_1012 -s 1012 -E linear -M grad --nt 500 -DC -i 20 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt800_1012 -s 1012 -E linear -M grad --nt 800 -DC -i 20 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt1000_1012 -s 1012 -E linear -M grad --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt50_1012 -s 1012 -E linear -M cem --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt200_1012 -s 1012 -E linear -M cem --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt300_1012 -s 1012 -E linear -M cem --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt500_1012 -s 1012 -E linear -M cem --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt800_1012 -s 1012 -E linear -M cem --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt1000_1012 -s 1012 -E linear -M cem --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt50_1012 -s 1012 -E linear -M tau-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt200_1012 -s 1012 -E linear -M tau-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt300_1012 -s 1012 -E linear -M tau-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt500_1012 -s 1012 -E linear -M tau-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt800_1012 -s 1012 -E linear -M tau-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt1000_1012 -s 1012 -E linear -M tau-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt50_1012 -s 1012 -E linear -M f-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt200_1012 -s 1012 -E linear -M f-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt300_1012 -s 1012 -E linear -M f-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt500_1012 -s 1012 -E linear -M f-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt800_1012 -s 1012 -E linear -M f-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt1000_1012 -s 1012 -E linear -M f-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt50_1012 -s 1012 -E linear -M rnn --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt200_1012 -s 1012 -E linear -M rnn --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt300_1012 -s 1012 -E linear -M rnn --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt500_1012 -s 1012 -E linear -M rnn --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt800_1012 -s 1012 -E linear -M rnn --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt1000_1012 -s 1012 -E linear -M rnn --nt 1000 -DC -i 20 -T 1000 --dt 0.02


##### Instance-05    STL=20, seed%1==1, 168 commands
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt50_1007 -s 1007 -E linear -M ours --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt200_1007 -s 1007 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt300_1007 -s 1007 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt500_1007 -s 1007 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt800_1007 -s 1007 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt1000_1007 -s 1007 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt50_1007 -s 1007 -E linear -M ours --nt 50 -DC -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt200_1007 -s 1007 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt300_1007 -s 1007 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt500_1007 -s 1007 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt800_1007 -s 1007 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt1000_1007 -s 1007 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt50_1007 -s 1007 -E linear -M grad --nt 50 -DC -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt200_1007 -s 1007 -E linear -M grad --nt 200 -DC -i 20 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt300_1007 -s 1007 -E linear -M grad --nt 300 -DC -i 20 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt500_1007 -s 1007 -E linear -M grad --nt 500 -DC -i 20 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt800_1007 -s 1007 -E linear -M grad --nt 800 -DC -i 20 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt1000_1007 -s 1007 -E linear -M grad --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt50_1007 -s 1007 -E linear -M cem --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt200_1007 -s 1007 -E linear -M cem --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt300_1007 -s 1007 -E linear -M cem --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt500_1007 -s 1007 -E linear -M cem --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt800_1007 -s 1007 -E linear -M cem --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt1000_1007 -s 1007 -E linear -M cem --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt50_1007 -s 1007 -E linear -M tau-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt200_1007 -s 1007 -E linear -M tau-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt300_1007 -s 1007 -E linear -M tau-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt500_1007 -s 1007 -E linear -M tau-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt800_1007 -s 1007 -E linear -M tau-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt1000_1007 -s 1007 -E linear -M tau-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt50_1007 -s 1007 -E linear -M f-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt200_1007 -s 1007 -E linear -M f-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt300_1007 -s 1007 -E linear -M f-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt500_1007 -s 1007 -E linear -M f-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt800_1007 -s 1007 -E linear -M f-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt1000_1007 -s 1007 -E linear -M f-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt50_1007 -s 1007 -E linear -M rnn --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt200_1007 -s 1007 -E linear -M rnn --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt300_1007 -s 1007 -E linear -M rnn --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt500_1007 -s 1007 -E linear -M rnn --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt800_1007 -s 1007 -E linear -M rnn --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt1000_1007 -s 1007 -E linear -M rnn --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt50_1009 -s 1009 -E linear -M ours --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt200_1009 -s 1009 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt300_1009 -s 1009 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt500_1009 -s 1009 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt800_1009 -s 1009 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt1000_1009 -s 1009 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt50_1009 -s 1009 -E linear -M ours --nt 50 -DC -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt200_1009 -s 1009 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt300_1009 -s 1009 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt500_1009 -s 1009 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt800_1009 -s 1009 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt1000_1009 -s 1009 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt50_1009 -s 1009 -E linear -M grad --nt 50 -DC -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt200_1009 -s 1009 -E linear -M grad --nt 200 -DC -i 20 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt300_1009 -s 1009 -E linear -M grad --nt 300 -DC -i 20 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt500_1009 -s 1009 -E linear -M grad --nt 500 -DC -i 20 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt800_1009 -s 1009 -E linear -M grad --nt 800 -DC -i 20 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt1000_1009 -s 1009 -E linear -M grad --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt50_1009 -s 1009 -E linear -M cem --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt200_1009 -s 1009 -E linear -M cem --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt300_1009 -s 1009 -E linear -M cem --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt500_1009 -s 1009 -E linear -M cem --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt800_1009 -s 1009 -E linear -M cem --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt1000_1009 -s 1009 -E linear -M cem --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt50_1009 -s 1009 -E linear -M tau-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt200_1009 -s 1009 -E linear -M tau-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt300_1009 -s 1009 -E linear -M tau-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt500_1009 -s 1009 -E linear -M tau-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt800_1009 -s 1009 -E linear -M tau-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt1000_1009 -s 1009 -E linear -M tau-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt50_1009 -s 1009 -E linear -M f-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt200_1009 -s 1009 -E linear -M f-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt300_1009 -s 1009 -E linear -M f-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt500_1009 -s 1009 -E linear -M f-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt800_1009 -s 1009 -E linear -M f-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt1000_1009 -s 1009 -E linear -M f-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt50_1009 -s 1009 -E linear -M rnn --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt200_1009 -s 1009 -E linear -M rnn --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt300_1009 -s 1009 -E linear -M rnn --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt500_1009 -s 1009 -E linear -M rnn --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt800_1009 -s 1009 -E linear -M rnn --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt1000_1009 -s 1009 -E linear -M rnn --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt50_1011 -s 1011 -E linear -M ours --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt200_1011 -s 1011 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt300_1011 -s 1011 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt500_1011 -s 1011 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt800_1011 -s 1011 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt1000_1011 -s 1011 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt50_1011 -s 1011 -E linear -M ours --nt 50 -DC -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt200_1011 -s 1011 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt300_1011 -s 1011 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt500_1011 -s 1011 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt800_1011 -s 1011 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt1000_1011 -s 1011 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt50_1011 -s 1011 -E linear -M grad --nt 50 -DC -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt200_1011 -s 1011 -E linear -M grad --nt 200 -DC -i 20 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt300_1011 -s 1011 -E linear -M grad --nt 300 -DC -i 20 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt500_1011 -s 1011 -E linear -M grad --nt 500 -DC -i 20 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt800_1011 -s 1011 -E linear -M grad --nt 800 -DC -i 20 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt1000_1011 -s 1011 -E linear -M grad --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt50_1011 -s 1011 -E linear -M cem --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt200_1011 -s 1011 -E linear -M cem --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt300_1011 -s 1011 -E linear -M cem --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt500_1011 -s 1011 -E linear -M cem --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt800_1011 -s 1011 -E linear -M cem --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt1000_1011 -s 1011 -E linear -M cem --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt50_1011 -s 1011 -E linear -M tau-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt200_1011 -s 1011 -E linear -M tau-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt300_1011 -s 1011 -E linear -M tau-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt500_1011 -s 1011 -E linear -M tau-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt800_1011 -s 1011 -E linear -M tau-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt1000_1011 -s 1011 -E linear -M tau-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt50_1011 -s 1011 -E linear -M f-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt200_1011 -s 1011 -E linear -M f-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt300_1011 -s 1011 -E linear -M f-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt500_1011 -s 1011 -E linear -M f-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt800_1011 -s 1011 -E linear -M f-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt1000_1011 -s 1011 -E linear -M f-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt50_1011 -s 1011 -E linear -M rnn --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt200_1011 -s 1011 -E linear -M rnn --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt300_1011 -s 1011 -E linear -M rnn --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt500_1011 -s 1011 -E linear -M rnn --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt800_1011 -s 1011 -E linear -M rnn --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt1000_1011 -s 1011 -E linear -M rnn --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt50_1013 -s 1013 -E linear -M ours --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt200_1013 -s 1013 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt300_1013 -s 1013 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt500_1013 -s 1013 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt800_1013 -s 1013 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_20_nt1000_1013 -s 1013 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt50_1013 -s 1013 -E linear -M ours --nt 50 -DC -i 20 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt200_1013 -s 1013 -E linear -M ours --nt 200 -DC -i 20 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt300_1013 -s 1013 -E linear -M ours --nt 300 -DC -i 20 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt500_1013 -s 1013 -E linear -M ours --nt 500 -DC -i 20 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt800_1013 -s 1013 -E linear -M ours --nt 800 -DC -i 20 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_20_nt1000_1013 -s 1013 -E linear -M ours --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt50_1013 -s 1013 -E linear -M grad --nt 50 -DC -i 20 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt200_1013 -s 1013 -E linear -M grad --nt 200 -DC -i 20 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt300_1013 -s 1013 -E linear -M grad --nt 300 -DC -i 20 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt500_1013 -s 1013 -E linear -M grad --nt 500 -DC -i 20 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt800_1013 -s 1013 -E linear -M grad --nt 800 -DC -i 20 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_20_nt1000_1013 -s 1013 -E linear -M grad --nt 1000 -DC -i 20 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt50_1013 -s 1013 -E linear -M cem --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt200_1013 -s 1013 -E linear -M cem --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt300_1013 -s 1013 -E linear -M cem --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt500_1013 -s 1013 -E linear -M cem --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt800_1013 -s 1013 -E linear -M cem --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_20_nt1000_1013 -s 1013 -E linear -M cem --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt50_1013 -s 1013 -E linear -M tau-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt200_1013 -s 1013 -E linear -M tau-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt300_1013 -s 1013 -E linear -M tau-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt500_1013 -s 1013 -E linear -M tau-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt800_1013 -s 1013 -E linear -M tau-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_20_nt1000_1013 -s 1013 -E linear -M tau-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt50_1013 -s 1013 -E linear -M f-mdp --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt200_1013 -s 1013 -E linear -M f-mdp --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt300_1013 -s 1013 -E linear -M f-mdp --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt500_1013 -s 1013 -E linear -M f-mdp --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt800_1013 -s 1013 -E linear -M f-mdp --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_20_nt1000_1013 -s 1013 -E linear -M f-mdp --nt 1000 -DC -i 20 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt50_1013 -s 1013 -E linear -M rnn --nt 50 -DC -i 20 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt200_1013 -s 1013 -E linear -M rnn --nt 200 -DC -i 20 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt300_1013 -s 1013 -E linear -M rnn --nt 300 -DC -i 20 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt500_1013 -s 1013 -E linear -M rnn --nt 500 -DC -i 20 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt800_1013 -s 1013 -E linear -M rnn --nt 800 -DC -i 20 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_20_nt1000_1013 -s 1013 -E linear -M rnn --nt 1000 -DC -i 20 -T 1000 --dt 0.02


##### Instance-06    STL=21, seed%1==0, 126 commands
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt50_1008 -s 1008 -E linear -M ours --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt200_1008 -s 1008 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt300_1008 -s 1008 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt500_1008 -s 1008 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt800_1008 -s 1008 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt1000_1008 -s 1008 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt50_1008 -s 1008 -E linear -M ours --nt 50 -DC -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt200_1008 -s 1008 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt300_1008 -s 1008 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt500_1008 -s 1008 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt800_1008 -s 1008 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt1000_1008 -s 1008 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt50_1008 -s 1008 -E linear -M grad --nt 50 -DC -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt200_1008 -s 1008 -E linear -M grad --nt 200 -DC -i 21 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt300_1008 -s 1008 -E linear -M grad --nt 300 -DC -i 21 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt500_1008 -s 1008 -E linear -M grad --nt 500 -DC -i 21 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt800_1008 -s 1008 -E linear -M grad --nt 800 -DC -i 21 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt1000_1008 -s 1008 -E linear -M grad --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt50_1008 -s 1008 -E linear -M cem --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt200_1008 -s 1008 -E linear -M cem --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt300_1008 -s 1008 -E linear -M cem --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt500_1008 -s 1008 -E linear -M cem --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt800_1008 -s 1008 -E linear -M cem --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt1000_1008 -s 1008 -E linear -M cem --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt50_1008 -s 1008 -E linear -M tau-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt200_1008 -s 1008 -E linear -M tau-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt300_1008 -s 1008 -E linear -M tau-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt500_1008 -s 1008 -E linear -M tau-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt800_1008 -s 1008 -E linear -M tau-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt1000_1008 -s 1008 -E linear -M tau-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt50_1008 -s 1008 -E linear -M f-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt200_1008 -s 1008 -E linear -M f-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt300_1008 -s 1008 -E linear -M f-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt500_1008 -s 1008 -E linear -M f-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt800_1008 -s 1008 -E linear -M f-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt1000_1008 -s 1008 -E linear -M f-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt50_1008 -s 1008 -E linear -M rnn --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt200_1008 -s 1008 -E linear -M rnn --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt300_1008 -s 1008 -E linear -M rnn --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt500_1008 -s 1008 -E linear -M rnn --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt800_1008 -s 1008 -E linear -M rnn --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt1000_1008 -s 1008 -E linear -M rnn --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt50_1010 -s 1010 -E linear -M ours --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt200_1010 -s 1010 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt300_1010 -s 1010 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt500_1010 -s 1010 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt800_1010 -s 1010 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt1000_1010 -s 1010 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt50_1010 -s 1010 -E linear -M ours --nt 50 -DC -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt200_1010 -s 1010 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt300_1010 -s 1010 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt500_1010 -s 1010 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt800_1010 -s 1010 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt1000_1010 -s 1010 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt50_1010 -s 1010 -E linear -M grad --nt 50 -DC -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt200_1010 -s 1010 -E linear -M grad --nt 200 -DC -i 21 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt300_1010 -s 1010 -E linear -M grad --nt 300 -DC -i 21 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt500_1010 -s 1010 -E linear -M grad --nt 500 -DC -i 21 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt800_1010 -s 1010 -E linear -M grad --nt 800 -DC -i 21 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt1000_1010 -s 1010 -E linear -M grad --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt50_1010 -s 1010 -E linear -M cem --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt200_1010 -s 1010 -E linear -M cem --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt300_1010 -s 1010 -E linear -M cem --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt500_1010 -s 1010 -E linear -M cem --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt800_1010 -s 1010 -E linear -M cem --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt1000_1010 -s 1010 -E linear -M cem --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt50_1010 -s 1010 -E linear -M tau-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt200_1010 -s 1010 -E linear -M tau-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt300_1010 -s 1010 -E linear -M tau-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt500_1010 -s 1010 -E linear -M tau-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt800_1010 -s 1010 -E linear -M tau-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt1000_1010 -s 1010 -E linear -M tau-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt50_1010 -s 1010 -E linear -M f-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt200_1010 -s 1010 -E linear -M f-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt300_1010 -s 1010 -E linear -M f-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt500_1010 -s 1010 -E linear -M f-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt800_1010 -s 1010 -E linear -M f-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt1000_1010 -s 1010 -E linear -M f-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt50_1010 -s 1010 -E linear -M rnn --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt200_1010 -s 1010 -E linear -M rnn --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt300_1010 -s 1010 -E linear -M rnn --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt500_1010 -s 1010 -E linear -M rnn --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt800_1010 -s 1010 -E linear -M rnn --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt1000_1010 -s 1010 -E linear -M rnn --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt50_1012 -s 1012 -E linear -M ours --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt200_1012 -s 1012 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt300_1012 -s 1012 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt500_1012 -s 1012 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt800_1012 -s 1012 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt1000_1012 -s 1012 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt50_1012 -s 1012 -E linear -M ours --nt 50 -DC -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt200_1012 -s 1012 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt300_1012 -s 1012 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt500_1012 -s 1012 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt800_1012 -s 1012 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt1000_1012 -s 1012 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt50_1012 -s 1012 -E linear -M grad --nt 50 -DC -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt200_1012 -s 1012 -E linear -M grad --nt 200 -DC -i 21 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt300_1012 -s 1012 -E linear -M grad --nt 300 -DC -i 21 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt500_1012 -s 1012 -E linear -M grad --nt 500 -DC -i 21 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt800_1012 -s 1012 -E linear -M grad --nt 800 -DC -i 21 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt1000_1012 -s 1012 -E linear -M grad --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt50_1012 -s 1012 -E linear -M cem --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt200_1012 -s 1012 -E linear -M cem --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt300_1012 -s 1012 -E linear -M cem --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt500_1012 -s 1012 -E linear -M cem --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt800_1012 -s 1012 -E linear -M cem --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt1000_1012 -s 1012 -E linear -M cem --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt50_1012 -s 1012 -E linear -M tau-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt200_1012 -s 1012 -E linear -M tau-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt300_1012 -s 1012 -E linear -M tau-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt500_1012 -s 1012 -E linear -M tau-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt800_1012 -s 1012 -E linear -M tau-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt1000_1012 -s 1012 -E linear -M tau-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt50_1012 -s 1012 -E linear -M f-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt200_1012 -s 1012 -E linear -M f-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt300_1012 -s 1012 -E linear -M f-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt500_1012 -s 1012 -E linear -M f-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt800_1012 -s 1012 -E linear -M f-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt1000_1012 -s 1012 -E linear -M f-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt50_1012 -s 1012 -E linear -M rnn --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt200_1012 -s 1012 -E linear -M rnn --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt300_1012 -s 1012 -E linear -M rnn --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt500_1012 -s 1012 -E linear -M rnn --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt800_1012 -s 1012 -E linear -M rnn --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt1000_1012 -s 1012 -E linear -M rnn --nt 1000 -DC -i 21 -T 1000 --dt 0.02


##### Instance-07    STL=21, seed%1==1, 168 commands
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt50_1007 -s 1007 -E linear -M ours --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt200_1007 -s 1007 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt300_1007 -s 1007 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt500_1007 -s 1007 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt800_1007 -s 1007 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt1000_1007 -s 1007 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt50_1007 -s 1007 -E linear -M ours --nt 50 -DC -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt200_1007 -s 1007 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt300_1007 -s 1007 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt500_1007 -s 1007 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt800_1007 -s 1007 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt1000_1007 -s 1007 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt50_1007 -s 1007 -E linear -M grad --nt 50 -DC -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt200_1007 -s 1007 -E linear -M grad --nt 200 -DC -i 21 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt300_1007 -s 1007 -E linear -M grad --nt 300 -DC -i 21 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt500_1007 -s 1007 -E linear -M grad --nt 500 -DC -i 21 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt800_1007 -s 1007 -E linear -M grad --nt 800 -DC -i 21 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt1000_1007 -s 1007 -E linear -M grad --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt50_1007 -s 1007 -E linear -M cem --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt200_1007 -s 1007 -E linear -M cem --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt300_1007 -s 1007 -E linear -M cem --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt500_1007 -s 1007 -E linear -M cem --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt800_1007 -s 1007 -E linear -M cem --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt1000_1007 -s 1007 -E linear -M cem --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt50_1007 -s 1007 -E linear -M tau-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt200_1007 -s 1007 -E linear -M tau-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt300_1007 -s 1007 -E linear -M tau-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt500_1007 -s 1007 -E linear -M tau-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt800_1007 -s 1007 -E linear -M tau-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt1000_1007 -s 1007 -E linear -M tau-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt50_1007 -s 1007 -E linear -M f-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt200_1007 -s 1007 -E linear -M f-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt300_1007 -s 1007 -E linear -M f-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt500_1007 -s 1007 -E linear -M f-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt800_1007 -s 1007 -E linear -M f-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt1000_1007 -s 1007 -E linear -M f-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt50_1007 -s 1007 -E linear -M rnn --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt200_1007 -s 1007 -E linear -M rnn --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt300_1007 -s 1007 -E linear -M rnn --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt500_1007 -s 1007 -E linear -M rnn --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt800_1007 -s 1007 -E linear -M rnn --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt1000_1007 -s 1007 -E linear -M rnn --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt50_1009 -s 1009 -E linear -M ours --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt200_1009 -s 1009 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt300_1009 -s 1009 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt500_1009 -s 1009 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt800_1009 -s 1009 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt1000_1009 -s 1009 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt50_1009 -s 1009 -E linear -M ours --nt 50 -DC -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt200_1009 -s 1009 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt300_1009 -s 1009 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt500_1009 -s 1009 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt800_1009 -s 1009 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt1000_1009 -s 1009 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt50_1009 -s 1009 -E linear -M grad --nt 50 -DC -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt200_1009 -s 1009 -E linear -M grad --nt 200 -DC -i 21 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt300_1009 -s 1009 -E linear -M grad --nt 300 -DC -i 21 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt500_1009 -s 1009 -E linear -M grad --nt 500 -DC -i 21 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt800_1009 -s 1009 -E linear -M grad --nt 800 -DC -i 21 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt1000_1009 -s 1009 -E linear -M grad --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt50_1009 -s 1009 -E linear -M cem --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt200_1009 -s 1009 -E linear -M cem --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt300_1009 -s 1009 -E linear -M cem --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt500_1009 -s 1009 -E linear -M cem --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt800_1009 -s 1009 -E linear -M cem --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt1000_1009 -s 1009 -E linear -M cem --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt50_1009 -s 1009 -E linear -M tau-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt200_1009 -s 1009 -E linear -M tau-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt300_1009 -s 1009 -E linear -M tau-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt500_1009 -s 1009 -E linear -M tau-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt800_1009 -s 1009 -E linear -M tau-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt1000_1009 -s 1009 -E linear -M tau-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt50_1009 -s 1009 -E linear -M f-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt200_1009 -s 1009 -E linear -M f-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt300_1009 -s 1009 -E linear -M f-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt500_1009 -s 1009 -E linear -M f-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt800_1009 -s 1009 -E linear -M f-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt1000_1009 -s 1009 -E linear -M f-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt50_1009 -s 1009 -E linear -M rnn --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt200_1009 -s 1009 -E linear -M rnn --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt300_1009 -s 1009 -E linear -M rnn --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt500_1009 -s 1009 -E linear -M rnn --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt800_1009 -s 1009 -E linear -M rnn --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt1000_1009 -s 1009 -E linear -M rnn --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt50_1011 -s 1011 -E linear -M ours --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt200_1011 -s 1011 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt300_1011 -s 1011 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt500_1011 -s 1011 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt800_1011 -s 1011 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt1000_1011 -s 1011 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt50_1011 -s 1011 -E linear -M ours --nt 50 -DC -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt200_1011 -s 1011 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt300_1011 -s 1011 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt500_1011 -s 1011 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt800_1011 -s 1011 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt1000_1011 -s 1011 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt50_1011 -s 1011 -E linear -M grad --nt 50 -DC -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt200_1011 -s 1011 -E linear -M grad --nt 200 -DC -i 21 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt300_1011 -s 1011 -E linear -M grad --nt 300 -DC -i 21 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt500_1011 -s 1011 -E linear -M grad --nt 500 -DC -i 21 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt800_1011 -s 1011 -E linear -M grad --nt 800 -DC -i 21 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt1000_1011 -s 1011 -E linear -M grad --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt50_1011 -s 1011 -E linear -M cem --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt200_1011 -s 1011 -E linear -M cem --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt300_1011 -s 1011 -E linear -M cem --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt500_1011 -s 1011 -E linear -M cem --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt800_1011 -s 1011 -E linear -M cem --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt1000_1011 -s 1011 -E linear -M cem --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt50_1011 -s 1011 -E linear -M tau-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt200_1011 -s 1011 -E linear -M tau-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt300_1011 -s 1011 -E linear -M tau-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt500_1011 -s 1011 -E linear -M tau-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt800_1011 -s 1011 -E linear -M tau-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt1000_1011 -s 1011 -E linear -M tau-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt50_1011 -s 1011 -E linear -M f-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt200_1011 -s 1011 -E linear -M f-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt300_1011 -s 1011 -E linear -M f-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt500_1011 -s 1011 -E linear -M f-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt800_1011 -s 1011 -E linear -M f-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt1000_1011 -s 1011 -E linear -M f-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt50_1011 -s 1011 -E linear -M rnn --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt200_1011 -s 1011 -E linear -M rnn --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt300_1011 -s 1011 -E linear -M rnn --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt500_1011 -s 1011 -E linear -M rnn --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt800_1011 -s 1011 -E linear -M rnn --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt1000_1011 -s 1011 -E linear -M rnn --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt50_1013 -s 1013 -E linear -M ours --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt200_1013 -s 1013 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt300_1013 -s 1013 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt500_1013 -s 1013 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt800_1013 -s 1013 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_21_nt1000_1013 -s 1013 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt50_1013 -s 1013 -E linear -M ours --nt 50 -DC -i 21 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt200_1013 -s 1013 -E linear -M ours --nt 200 -DC -i 21 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt300_1013 -s 1013 -E linear -M ours --nt 300 -DC -i 21 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt500_1013 -s 1013 -E linear -M ours --nt 500 -DC -i 21 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt800_1013 -s 1013 -E linear -M ours --nt 800 -DC -i 21 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_21_nt1000_1013 -s 1013 -E linear -M ours --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt50_1013 -s 1013 -E linear -M grad --nt 50 -DC -i 21 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt200_1013 -s 1013 -E linear -M grad --nt 200 -DC -i 21 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt300_1013 -s 1013 -E linear -M grad --nt 300 -DC -i 21 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt500_1013 -s 1013 -E linear -M grad --nt 500 -DC -i 21 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt800_1013 -s 1013 -E linear -M grad --nt 800 -DC -i 21 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_21_nt1000_1013 -s 1013 -E linear -M grad --nt 1000 -DC -i 21 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt50_1013 -s 1013 -E linear -M cem --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt200_1013 -s 1013 -E linear -M cem --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt300_1013 -s 1013 -E linear -M cem --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt500_1013 -s 1013 -E linear -M cem --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt800_1013 -s 1013 -E linear -M cem --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_21_nt1000_1013 -s 1013 -E linear -M cem --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt50_1013 -s 1013 -E linear -M tau-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt200_1013 -s 1013 -E linear -M tau-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt300_1013 -s 1013 -E linear -M tau-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt500_1013 -s 1013 -E linear -M tau-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt800_1013 -s 1013 -E linear -M tau-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_21_nt1000_1013 -s 1013 -E linear -M tau-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt50_1013 -s 1013 -E linear -M f-mdp --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt200_1013 -s 1013 -E linear -M f-mdp --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt300_1013 -s 1013 -E linear -M f-mdp --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt500_1013 -s 1013 -E linear -M f-mdp --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt800_1013 -s 1013 -E linear -M f-mdp --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_21_nt1000_1013 -s 1013 -E linear -M f-mdp --nt 1000 -DC -i 21 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt50_1013 -s 1013 -E linear -M rnn --nt 50 -DC -i 21 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt200_1013 -s 1013 -E linear -M rnn --nt 200 -DC -i 21 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt300_1013 -s 1013 -E linear -M rnn --nt 300 -DC -i 21 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt500_1013 -s 1013 -E linear -M rnn --nt 500 -DC -i 21 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt800_1013 -s 1013 -E linear -M rnn --nt 800 -DC -i 21 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_21_nt1000_1013 -s 1013 -E linear -M rnn --nt 1000 -DC -i 21 -T 1000 --dt 0.02


##### Instance-08    STL=22, seed%1==0, 126 commands
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt50_1008 -s 1008 -E linear -M ours --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt200_1008 -s 1008 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt300_1008 -s 1008 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt500_1008 -s 1008 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt800_1008 -s 1008 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt1000_1008 -s 1008 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt50_1008 -s 1008 -E linear -M ours --nt 50 -DC -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt200_1008 -s 1008 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt300_1008 -s 1008 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt500_1008 -s 1008 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt800_1008 -s 1008 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt1000_1008 -s 1008 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt50_1008 -s 1008 -E linear -M grad --nt 50 -DC -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt200_1008 -s 1008 -E linear -M grad --nt 200 -DC -i 22 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt300_1008 -s 1008 -E linear -M grad --nt 300 -DC -i 22 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt500_1008 -s 1008 -E linear -M grad --nt 500 -DC -i 22 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt800_1008 -s 1008 -E linear -M grad --nt 800 -DC -i 22 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt1000_1008 -s 1008 -E linear -M grad --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt50_1008 -s 1008 -E linear -M cem --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt200_1008 -s 1008 -E linear -M cem --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt300_1008 -s 1008 -E linear -M cem --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt500_1008 -s 1008 -E linear -M cem --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt800_1008 -s 1008 -E linear -M cem --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt1000_1008 -s 1008 -E linear -M cem --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt50_1008 -s 1008 -E linear -M tau-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt200_1008 -s 1008 -E linear -M tau-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt300_1008 -s 1008 -E linear -M tau-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt500_1008 -s 1008 -E linear -M tau-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt800_1008 -s 1008 -E linear -M tau-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt1000_1008 -s 1008 -E linear -M tau-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt50_1008 -s 1008 -E linear -M f-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt200_1008 -s 1008 -E linear -M f-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt300_1008 -s 1008 -E linear -M f-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt500_1008 -s 1008 -E linear -M f-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt800_1008 -s 1008 -E linear -M f-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt1000_1008 -s 1008 -E linear -M f-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt50_1008 -s 1008 -E linear -M rnn --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt200_1008 -s 1008 -E linear -M rnn --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt300_1008 -s 1008 -E linear -M rnn --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt500_1008 -s 1008 -E linear -M rnn --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt800_1008 -s 1008 -E linear -M rnn --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt1000_1008 -s 1008 -E linear -M rnn --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt50_1010 -s 1010 -E linear -M ours --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt200_1010 -s 1010 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt300_1010 -s 1010 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt500_1010 -s 1010 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt800_1010 -s 1010 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt1000_1010 -s 1010 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt50_1010 -s 1010 -E linear -M ours --nt 50 -DC -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt200_1010 -s 1010 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt300_1010 -s 1010 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt500_1010 -s 1010 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt800_1010 -s 1010 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt1000_1010 -s 1010 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt50_1010 -s 1010 -E linear -M grad --nt 50 -DC -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt200_1010 -s 1010 -E linear -M grad --nt 200 -DC -i 22 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt300_1010 -s 1010 -E linear -M grad --nt 300 -DC -i 22 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt500_1010 -s 1010 -E linear -M grad --nt 500 -DC -i 22 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt800_1010 -s 1010 -E linear -M grad --nt 800 -DC -i 22 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt1000_1010 -s 1010 -E linear -M grad --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt50_1010 -s 1010 -E linear -M cem --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt200_1010 -s 1010 -E linear -M cem --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt300_1010 -s 1010 -E linear -M cem --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt500_1010 -s 1010 -E linear -M cem --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt800_1010 -s 1010 -E linear -M cem --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt1000_1010 -s 1010 -E linear -M cem --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt50_1010 -s 1010 -E linear -M tau-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt200_1010 -s 1010 -E linear -M tau-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt300_1010 -s 1010 -E linear -M tau-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt500_1010 -s 1010 -E linear -M tau-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt800_1010 -s 1010 -E linear -M tau-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt1000_1010 -s 1010 -E linear -M tau-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt50_1010 -s 1010 -E linear -M f-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt200_1010 -s 1010 -E linear -M f-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt300_1010 -s 1010 -E linear -M f-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt500_1010 -s 1010 -E linear -M f-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt800_1010 -s 1010 -E linear -M f-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt1000_1010 -s 1010 -E linear -M f-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt50_1010 -s 1010 -E linear -M rnn --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt200_1010 -s 1010 -E linear -M rnn --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt300_1010 -s 1010 -E linear -M rnn --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt500_1010 -s 1010 -E linear -M rnn --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt800_1010 -s 1010 -E linear -M rnn --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt1000_1010 -s 1010 -E linear -M rnn --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt50_1012 -s 1012 -E linear -M ours --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt200_1012 -s 1012 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt300_1012 -s 1012 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt500_1012 -s 1012 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt800_1012 -s 1012 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt1000_1012 -s 1012 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt50_1012 -s 1012 -E linear -M ours --nt 50 -DC -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt200_1012 -s 1012 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt300_1012 -s 1012 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt500_1012 -s 1012 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt800_1012 -s 1012 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt1000_1012 -s 1012 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt50_1012 -s 1012 -E linear -M grad --nt 50 -DC -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt200_1012 -s 1012 -E linear -M grad --nt 200 -DC -i 22 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt300_1012 -s 1012 -E linear -M grad --nt 300 -DC -i 22 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt500_1012 -s 1012 -E linear -M grad --nt 500 -DC -i 22 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt800_1012 -s 1012 -E linear -M grad --nt 800 -DC -i 22 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt1000_1012 -s 1012 -E linear -M grad --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt50_1012 -s 1012 -E linear -M cem --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt200_1012 -s 1012 -E linear -M cem --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt300_1012 -s 1012 -E linear -M cem --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt500_1012 -s 1012 -E linear -M cem --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt800_1012 -s 1012 -E linear -M cem --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt1000_1012 -s 1012 -E linear -M cem --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt50_1012 -s 1012 -E linear -M tau-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt200_1012 -s 1012 -E linear -M tau-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt300_1012 -s 1012 -E linear -M tau-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt500_1012 -s 1012 -E linear -M tau-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt800_1012 -s 1012 -E linear -M tau-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt1000_1012 -s 1012 -E linear -M tau-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt50_1012 -s 1012 -E linear -M f-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt200_1012 -s 1012 -E linear -M f-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt300_1012 -s 1012 -E linear -M f-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt500_1012 -s 1012 -E linear -M f-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt800_1012 -s 1012 -E linear -M f-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt1000_1012 -s 1012 -E linear -M f-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt50_1012 -s 1012 -E linear -M rnn --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt200_1012 -s 1012 -E linear -M rnn --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt300_1012 -s 1012 -E linear -M rnn --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt500_1012 -s 1012 -E linear -M rnn --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt800_1012 -s 1012 -E linear -M rnn --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt1000_1012 -s 1012 -E linear -M rnn --nt 1000 -DC -i 22 -T 1000 --dt 0.02


##### Instance-09    STL=22, seed%1==1, 168 commands
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt50_1007 -s 1007 -E linear -M ours --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt200_1007 -s 1007 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt300_1007 -s 1007 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt500_1007 -s 1007 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt800_1007 -s 1007 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt1000_1007 -s 1007 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt50_1007 -s 1007 -E linear -M ours --nt 50 -DC -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt200_1007 -s 1007 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt300_1007 -s 1007 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt500_1007 -s 1007 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt800_1007 -s 1007 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt1000_1007 -s 1007 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt50_1007 -s 1007 -E linear -M grad --nt 50 -DC -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt200_1007 -s 1007 -E linear -M grad --nt 200 -DC -i 22 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt300_1007 -s 1007 -E linear -M grad --nt 300 -DC -i 22 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt500_1007 -s 1007 -E linear -M grad --nt 500 -DC -i 22 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt800_1007 -s 1007 -E linear -M grad --nt 800 -DC -i 22 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt1000_1007 -s 1007 -E linear -M grad --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt50_1007 -s 1007 -E linear -M cem --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt200_1007 -s 1007 -E linear -M cem --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt300_1007 -s 1007 -E linear -M cem --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt500_1007 -s 1007 -E linear -M cem --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt800_1007 -s 1007 -E linear -M cem --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt1000_1007 -s 1007 -E linear -M cem --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt50_1007 -s 1007 -E linear -M tau-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt200_1007 -s 1007 -E linear -M tau-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt300_1007 -s 1007 -E linear -M tau-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt500_1007 -s 1007 -E linear -M tau-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt800_1007 -s 1007 -E linear -M tau-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt1000_1007 -s 1007 -E linear -M tau-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt50_1007 -s 1007 -E linear -M f-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt200_1007 -s 1007 -E linear -M f-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt300_1007 -s 1007 -E linear -M f-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt500_1007 -s 1007 -E linear -M f-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt800_1007 -s 1007 -E linear -M f-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt1000_1007 -s 1007 -E linear -M f-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt50_1007 -s 1007 -E linear -M rnn --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt200_1007 -s 1007 -E linear -M rnn --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt300_1007 -s 1007 -E linear -M rnn --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt500_1007 -s 1007 -E linear -M rnn --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt800_1007 -s 1007 -E linear -M rnn --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt1000_1007 -s 1007 -E linear -M rnn --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt50_1009 -s 1009 -E linear -M ours --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt200_1009 -s 1009 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt300_1009 -s 1009 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt500_1009 -s 1009 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt800_1009 -s 1009 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt1000_1009 -s 1009 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt50_1009 -s 1009 -E linear -M ours --nt 50 -DC -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt200_1009 -s 1009 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt300_1009 -s 1009 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt500_1009 -s 1009 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt800_1009 -s 1009 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt1000_1009 -s 1009 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt50_1009 -s 1009 -E linear -M grad --nt 50 -DC -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt200_1009 -s 1009 -E linear -M grad --nt 200 -DC -i 22 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt300_1009 -s 1009 -E linear -M grad --nt 300 -DC -i 22 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt500_1009 -s 1009 -E linear -M grad --nt 500 -DC -i 22 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt800_1009 -s 1009 -E linear -M grad --nt 800 -DC -i 22 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt1000_1009 -s 1009 -E linear -M grad --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt50_1009 -s 1009 -E linear -M cem --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt200_1009 -s 1009 -E linear -M cem --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt300_1009 -s 1009 -E linear -M cem --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt500_1009 -s 1009 -E linear -M cem --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt800_1009 -s 1009 -E linear -M cem --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt1000_1009 -s 1009 -E linear -M cem --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt50_1009 -s 1009 -E linear -M tau-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt200_1009 -s 1009 -E linear -M tau-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt300_1009 -s 1009 -E linear -M tau-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt500_1009 -s 1009 -E linear -M tau-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt800_1009 -s 1009 -E linear -M tau-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt1000_1009 -s 1009 -E linear -M tau-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt50_1009 -s 1009 -E linear -M f-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt200_1009 -s 1009 -E linear -M f-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt300_1009 -s 1009 -E linear -M f-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt500_1009 -s 1009 -E linear -M f-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt800_1009 -s 1009 -E linear -M f-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt1000_1009 -s 1009 -E linear -M f-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt50_1009 -s 1009 -E linear -M rnn --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt200_1009 -s 1009 -E linear -M rnn --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt300_1009 -s 1009 -E linear -M rnn --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt500_1009 -s 1009 -E linear -M rnn --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt800_1009 -s 1009 -E linear -M rnn --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt1000_1009 -s 1009 -E linear -M rnn --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt50_1011 -s 1011 -E linear -M ours --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt200_1011 -s 1011 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt300_1011 -s 1011 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt500_1011 -s 1011 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt800_1011 -s 1011 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt1000_1011 -s 1011 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt50_1011 -s 1011 -E linear -M ours --nt 50 -DC -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt200_1011 -s 1011 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt300_1011 -s 1011 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt500_1011 -s 1011 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt800_1011 -s 1011 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt1000_1011 -s 1011 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt50_1011 -s 1011 -E linear -M grad --nt 50 -DC -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt200_1011 -s 1011 -E linear -M grad --nt 200 -DC -i 22 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt300_1011 -s 1011 -E linear -M grad --nt 300 -DC -i 22 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt500_1011 -s 1011 -E linear -M grad --nt 500 -DC -i 22 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt800_1011 -s 1011 -E linear -M grad --nt 800 -DC -i 22 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt1000_1011 -s 1011 -E linear -M grad --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt50_1011 -s 1011 -E linear -M cem --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt200_1011 -s 1011 -E linear -M cem --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt300_1011 -s 1011 -E linear -M cem --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt500_1011 -s 1011 -E linear -M cem --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt800_1011 -s 1011 -E linear -M cem --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt1000_1011 -s 1011 -E linear -M cem --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt50_1011 -s 1011 -E linear -M tau-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt200_1011 -s 1011 -E linear -M tau-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt300_1011 -s 1011 -E linear -M tau-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt500_1011 -s 1011 -E linear -M tau-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt800_1011 -s 1011 -E linear -M tau-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt1000_1011 -s 1011 -E linear -M tau-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt50_1011 -s 1011 -E linear -M f-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt200_1011 -s 1011 -E linear -M f-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt300_1011 -s 1011 -E linear -M f-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt500_1011 -s 1011 -E linear -M f-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt800_1011 -s 1011 -E linear -M f-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt1000_1011 -s 1011 -E linear -M f-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt50_1011 -s 1011 -E linear -M rnn --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt200_1011 -s 1011 -E linear -M rnn --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt300_1011 -s 1011 -E linear -M rnn --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt500_1011 -s 1011 -E linear -M rnn --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt800_1011 -s 1011 -E linear -M rnn --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt1000_1011 -s 1011 -E linear -M rnn --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt50_1013 -s 1013 -E linear -M ours --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt200_1013 -s 1013 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt300_1013 -s 1013 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt500_1013 -s 1013 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt800_1013 -s 1013 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_0ours_22_nt1000_1013 -s 1013 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt50_1013 -s 1013 -E linear -M ours --nt 50 -DC -i 22 -T 2000 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt200_1013 -s 1013 -E linear -M ours --nt 200 -DC -i 22 -T 1000 --dt 0.1 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt300_1013 -s 1013 -E linear -M ours --nt 300 -DC -i 22 -T 1000 --dt 0.07 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt500_1013 -s 1013 -E linear -M ours --nt 500 -DC -i 22 -T 1000 --dt 0.04 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt800_1013 -s 1013 -E linear -M ours --nt 800 -DC -i 22 -T 1000 --dt 0.025 --oursB
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_1oursB_22_nt1000_1013 -s 1013 -E linear -M ours --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --oursB
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt50_1013 -s 1013 -E linear -M grad --nt 50 -DC -i 22 -T 2000 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt200_1013 -s 1013 -E linear -M grad --nt 200 -DC -i 22 -T 1000 --dt 0.1 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt300_1013 -s 1013 -E linear -M grad --nt 300 -DC -i 22 -T 1000 --dt 0.07 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt500_1013 -s 1013 -E linear -M grad --nt 500 -DC -i 22 -T 1000 --dt 0.04 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt800_1013 -s 1013 -E linear -M grad --nt 800 -DC -i 22 -T 1000 --dt 0.025 --lr 2e-4
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_2grad_22_nt1000_1013 -s 1013 -E linear -M grad --nt 1000 -DC -i 22 -T 1000 --dt 0.02 --lr 2e-4
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt50_1013 -s 1013 -E linear -M cem --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt200_1013 -s 1013 -E linear -M cem --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt300_1013 -s 1013 -E linear -M cem --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt500_1013 -s 1013 -E linear -M cem --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt800_1013 -s 1013 -E linear -M cem --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_3cem_22_nt1000_1013 -s 1013 -E linear -M cem --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt50_1013 -s 1013 -E linear -M tau-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt200_1013 -s 1013 -E linear -M tau-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt300_1013 -s 1013 -E linear -M tau-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt500_1013 -s 1013 -E linear -M tau-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt800_1013 -s 1013 -E linear -M tau-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_4taumdp_22_nt1000_1013 -s 1013 -E linear -M tau-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt50_1013 -s 1013 -E linear -M f-mdp --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt200_1013 -s 1013 -E linear -M f-mdp --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt300_1013 -s 1013 -E linear -M f-mdp --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt500_1013 -s 1013 -E linear -M f-mdp --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt800_1013 -s 1013 -E linear -M f-mdp --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_6fmdp_22_nt1000_1013 -s 1013 -E linear -M f-mdp --nt 1000 -DC -i 22 -T 1000 --dt 0.02
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt50_1013 -s 1013 -E linear -M rnn --nt 50 -DC -i 22 -T 2000
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt200_1013 -s 1013 -E linear -M rnn --nt 200 -DC -i 22 -T 1000 --dt 0.1
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt300_1013 -s 1013 -E linear -M rnn --nt 300 -DC -i 22 -T 1000 --dt 0.07
python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt500_1013 -s 1013 -E linear -M rnn --nt 500 -DC -i 22 -T 1000 --dt 0.04
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt800_1013 -s 1013 -E linear -M rnn --nt 800 -DC -i 22 -T 1000 --dt 0.025
XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python -m tgpo.train_tgpo -e bolt_0lin_5rnn_22_nt1000_1013 -s 1013 -E linear -M rnn --nt 1000 -DC -i 22 -T 1000 --dt 0.02


